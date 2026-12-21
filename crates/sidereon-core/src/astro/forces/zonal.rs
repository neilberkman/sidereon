//! Axisymmetric Earth zonal harmonic gravity through degree 6.
//!
//! The acceleration is formed from the zonal part of the geopotential
//! `U_n = -mu * J_n * Re^n * P_n(z/r) / r^(n+1)`, using the closed-form
//! Legendre polynomials listed by Montenbruck & Gill, "Satellite Orbits",
//! section 3.2, and Vallado, "Fundamentals of Astrodynamics and Applications",
//! section 8.7. The Earth pole is the inertial +Z axis, matching the existing
//! J2 force model. The position partials of the acceleration are the second
//! derivatives of the same potential, in closed form.

mod orekit;

use super::scaled::{wide_norm_squared, ForceScalar, Wide};
use crate::astro::constants::{
    J2_EARTH, J3_EARTH, J4_EARTH, J5_EARTH, J6_EARTH, MU_EARTH, RE_EARTH,
};
use crate::astro::error::PropagationError;
use crate::astro::forces::geopotential::TideSystem;
use crate::astro::forces::r#trait::{
    expect_parameter_count, finite_acceleration, finite_partials, non_finite, validate_position,
    AccelerationPartials, ForceModel,
};
use crate::astro::math::powi;
use crate::astro::propagator::api::PropagationContext;
use crate::astro::state::CartesianState;
use crate::validate;
use nalgebra::{Matrix3, Vector3};

/// Active zonal harmonic degrees for [`ZonalGravity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZonalDegrees {
    /// Include the J2 oblateness term.
    pub j2: bool,
    /// Include the J3 odd zonal term.
    pub j3: bool,
    /// Include the J4 zonal term.
    pub j4: bool,
    /// Include the J5 zonal term.
    pub j5: bool,
    /// Include the J6 zonal term.
    pub j6: bool,
}

impl ZonalDegrees {
    /// No zonal degrees.
    pub const NONE: Self = Self {
        j2: false,
        j3: false,
        j4: false,
        j5: false,
        j6: false,
    };

    /// J2 only.
    pub const J2_ONLY: Self = Self {
        j2: true,
        j3: false,
        j4: false,
        j5: false,
        j6: false,
    };

    /// J2 through J6.
    pub const J2_THROUGH_J6: Self = Self {
        j2: true,
        j3: true,
        j4: true,
        j5: true,
        j6: true,
    };

    /// J3 through J6, useful when layering on the legacy [`crate::astro::forces::J2Gravity`].
    pub const J3_THROUGH_J6: Self = Self {
        j2: false,
        j3: true,
        j4: true,
        j5: true,
        j6: true,
    };

    /// Build a consecutive active set from J2 through `max_degree`.
    pub fn through(max_degree: u8) -> Result<Self, PropagationError> {
        if !(2..=6).contains(&max_degree) {
            return Err(PropagationError::InvalidInput(
                "zonal max_degree must be in 2..=6".to_string(),
            ));
        }
        Ok(Self {
            j2: max_degree >= 2,
            j3: max_degree >= 3,
            j4: max_degree >= 4,
            j5: max_degree >= 5,
            j6: max_degree >= 6,
        })
    }

    fn is_active(self, degree: u8) -> bool {
        match degree {
            2 => self.j2,
            3 => self.j3,
            4 => self.j4,
            5 => self.j5,
            6 => self.j6,
            _ => false,
        }
    }
}

/// Unnormalized zonal harmonic coefficients through degree 6.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZonalCoefficients {
    /// J2 coefficient, dimensionless.
    pub j2: f64,
    /// J3 coefficient, dimensionless.
    pub j3: f64,
    /// J4 coefficient, dimensionless.
    pub j4: f64,
    /// J5 coefficient, dimensionless.
    pub j5: f64,
    /// J6 coefficient, dimensionless.
    pub j6: f64,
    /// Tide system of `j2`. `j2 = -sqrt(5) C20`, so it carries whatever
    /// permanent tide `C20` holds; the default coefficients are EGM96's, which
    /// are tide-free.
    pub tide_system: TideSystem,
}

impl Default for ZonalCoefficients {
    fn default() -> Self {
        Self {
            j2: J2_EARTH,
            j3: J3_EARTH,
            j4: J4_EARTH,
            j5: J5_EARTH,
            j6: J6_EARTH,
            tide_system: TideSystem::TideFree,
        }
    }
}

impl ZonalCoefficients {
    fn get(self, degree: u8) -> f64 {
        match degree {
            2 => self.j2,
            3 => self.j3,
            4 => self.j4,
            5 => self.j5,
            6 => self.j6,
            _ => 0.0,
        }
    }
}

/// Closed-form zonal gravity perturbation through degree 6.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZonalGravity {
    /// Gravitational parameter, km^3/s^2.
    pub mu_km3_s2: f64,
    /// Reference equatorial radius, km.
    pub re_km: f64,
    /// Active zonal degrees.
    pub degrees: ZonalDegrees,
    /// Unnormalized zonal coefficients.
    pub coefficients: ZonalCoefficients,
}

impl Default for ZonalGravity {
    fn default() -> Self {
        Self {
            mu_km3_s2: MU_EARTH,
            re_km: RE_EARTH,
            degrees: ZonalDegrees::J2_THROUGH_J6,
            coefficients: ZonalCoefficients::default(),
        }
    }
}

impl ZonalGravity {
    /// Build zonal gravity with explicit parameters.
    pub fn new(
        mu_km3_s2: f64,
        re_km: f64,
        degrees: ZonalDegrees,
        coefficients: ZonalCoefficients,
    ) -> Self {
        Self {
            mu_km3_s2,
            re_km,
            degrees,
            coefficients,
        }
    }

    /// Earth J2 through J6 zonal gravity using the crate constants.
    pub fn earth_j2_through_j6() -> Self {
        Self::default()
    }

    /// Earth J3 through J6 zonal gravity using the crate constants.
    pub fn earth_j3_through_j6() -> Self {
        Self {
            degrees: ZonalDegrees::J3_THROUGH_J6,
            ..Self::default()
        }
    }
}

impl ForceModel for ZonalGravity {
    fn check_configuration(&self, _ctx: &PropagationContext) -> Result<(), PropagationError> {
        // Without an active degree the constants are not read.
        if self.degrees == ZonalDegrees::NONE {
            return Ok(());
        }
        self.validate_constants()
    }

    fn accumulate_si(
        &self,
        evaluation: &mut super::si::Evaluation<'_>,
        _parameters: &[f64],
        _partials: &mut [[f64; 3]],
    ) -> Result<(), PropagationError> {
        let force = self
            .acceleration_and_position_partials_si(evaluation.position)
            .or_else(|_| super::si::position_only_km_fallback(self, evaluation))?;
        evaluation.add(super::si::position_only(force));
        Ok(())
    }

    fn acceleration(
        &self,
        state: &CartesianState,
        ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        if let Some(result) = super::si::acceleration(self, None, state, ctx) {
            return result;
        }
        if self.degrees == ZonalDegrees::NONE {
            return Ok(Vector3::zeros());
        }
        self.validate(state)?;
        let r_mag2 = state.position_km.norm_squared();
        let r_mag = r_mag2.sqrt();
        let s = state.position_km.z / r_mag;

        let mut accel = Vector3::zeros();
        for degree in 2_u8..=6 {
            if self.degrees.is_active(degree) {
                accel += zonal_degree_acceleration(
                    state.position_km,
                    r_mag,
                    s,
                    degree,
                    self.mu_km3_s2,
                    self.re_km,
                    self.coefficients.get(degree),
                );
            }
        }
        if self.powers_are_finite(r_mag) && accel.iter().all(|value| value.is_finite()) {
            return Ok(accel);
        }
        finite_acceleration(Vector3::from(self.scaled_sum(
            state,
            |[x, y, z], r, degree, common| {
                let s = z / r;
                let n = Wide::from(f64::from(degree));
                let one = Wide::from(1.0);
                let (p, dp) = legendre_and_derivative(degree, s);
                let xy_bracket = (n + one) * p + s * dp;
                let z_bracket = (n + one) * s * p - (one - s * s) * dp;
                let xy_scale = common / r.powi(u32::from(degree) + 3);
                let z_scale = common / r.powi(u32::from(degree) + 2);
                [
                    xy_scale * x * xy_bracket,
                    xy_scale * y * xy_bracket,
                    z_scale * z_bracket,
                ]
            },
        )))
    }

    fn acceleration_partials(
        &self,
        parameters: &[f64],
        state: &CartesianState,
        ctx: &PropagationContext,
    ) -> Result<AccelerationPartials, PropagationError> {
        if let Some(result) = super::si::acceleration_partials(self, parameters, state, ctx) {
            return result;
        }
        expect_parameter_count(parameters, 0)?;
        if self.degrees == ZonalDegrees::NONE {
            return Ok(AccelerationPartials::zeros());
        }
        self.validate(state)?;
        let r_mag2 = state.position_km.norm_squared();
        let r_mag = r_mag2.sqrt();
        let s = state.position_km.z / r_mag;

        let mut gradient = Matrix3::zeros();
        for degree in 2_u8..=6 {
            if self.degrees.is_active(degree) {
                gradient += zonal_degree_gradient(
                    state.position_km,
                    r_mag,
                    s,
                    degree,
                    self.mu_km3_s2,
                    self.re_km,
                    self.coefficients.get(degree),
                );
            }
        }
        if self.powers_are_finite(r_mag) && gradient.iter().all(|value| value.is_finite()) {
            return Ok(AccelerationPartials::position_only(gradient));
        }
        finite_partials(AccelerationPartials::position_only(
            Matrix3::from_row_slice(&self.scaled_sum(state, scaled_zonal_gradient)),
        ))
    }
}

impl ZonalGravity {
    fn validate(&self, state: &CartesianState) -> Result<(), PropagationError> {
        validate_position(state)?;
        if state.position_km.iter().all(|&value| value == 0.0) {
            return Err(PropagationError::NumericalFailure(
                "Zero position magnitude".to_string(),
            ));
        }
        self.validate_constants()
    }

    fn validate_constants(&self) -> Result<(), PropagationError> {
        validate::finite_slice(&[self.mu_km3_s2, self.re_km], "zonal constants")
            .map_err(non_finite)?;
        for degree in (2..=6).filter(|&degree| self.degrees.is_active(degree)) {
            validate::finite(self.coefficients.get(degree), "active zonal coefficients")
                .map_err(non_finite)?;
        }
        Ok(())
    }

    fn powers_are_finite(&self, radius: f64) -> bool {
        (2_u8..=6)
            .rev()
            .find(|&degree| self.degrees.is_active(degree))
            .is_none_or(|degree| powi(radius, i32::from(degree) + 3).is_finite())
    }

    /// Evaluate the same degree sum when an intermediate exceeds the
    /// binary64 exponent range, including before cancellation between degrees.
    fn scaled_sum<const N: usize>(
        &self,
        state: &CartesianState,
        term: impl Fn([Wide; 3], Wide, u8, Wide) -> [Wide; N],
    ) -> [f64; N] {
        let position = state.position_array().map(Wide::from);
        let radius = wide_norm_squared(position).sqrt();
        let mut sum = [Wide::from(0.0); N];
        for degree in (2..=6).filter(|&degree| self.degrees.is_active(degree)) {
            let common = Wide::from(self.mu_km3_s2)
                * Wide::from(self.coefficients.get(degree))
                * Wide::from(self.re_km).powi(u32::from(degree));
            for (total, entry) in sum.iter_mut().zip(term(position, radius, degree, common)) {
                *total = *total + entry;
            }
        }
        sum.map(Wide::value)
    }
}

fn scaled_zonal_gradient(
    [x, y, z]: [Wide; 3],
    radius: Wide,
    degree: u8,
    common: Wide,
) -> [Wide; 9] {
    let (x, y, s) = (x / radius, y / radius, z / radius);
    let (p, dp) = legendre_and_derivative(degree, s);
    let ddp = legendre_second_derivative(degree, s);
    let n = f64::from(degree);
    let one_minus_s2 = Wide::from(1.0) - s * s;
    let a = Wide::from(n + 1.0) * p + s * dp;
    let da = Wide::from(n + 2.0) * dp + s * ddp;
    let b = Wide::from(n + 1.0) * s * p - one_minus_s2 * dp;
    let db = Wide::from(n + 1.0) * p + Wide::from(n + 3.0) * s * dp - one_minus_s2 * ddp;
    let xy_cross = -(s * da + Wide::from(n + 3.0) * a);
    let xz = one_minus_s2 * da - Wide::from(n + 3.0) * s * a;
    let zz = one_minus_s2 * db - Wide::from(n + 2.0) * s * b;
    let scale = common / radius.powi(u32::from(degree) + 3);
    [
        a + x * x * xy_cross,
        x * y * xy_cross,
        x * xz,
        x * y * xy_cross,
        a + y * y * xy_cross,
        y * xz,
        x * xz,
        y * xz,
        zz,
    ]
    .map(|entry| entry * scale)
}

fn zonal_degree_acceleration(
    position_km: Vector3<f64>,
    r_mag: f64,
    s: f64,
    degree: u8,
    mu_km3_s2: f64,
    re_km: f64,
    coefficient: f64,
) -> Vector3<f64> {
    let degree_i32 = i32::from(degree);
    let degree_f64 = f64::from(degree);
    let (p, dp) = legendre_and_derivative(degree, s);
    let common = mu_km3_s2 * coefficient * powi(re_km, degree_i32);
    let xy_bracket = (degree_f64 + 1.0) * p + s * dp;
    let z_bracket = (degree_f64 + 1.0) * s * p - (1.0 - s * s) * dp;
    let xy_scale = common / powi(r_mag, degree_i32 + 3);
    let z_scale = common / powi(r_mag, degree_i32 + 2);

    Vector3::new(
        xy_scale * position_km.x * xy_bracket,
        xy_scale * position_km.y * xy_bracket,
        z_scale * z_bracket,
    )
}

/// Position gradient of [`zonal_degree_acceleration`].
///
/// With `A = (n + 1) P + s P'` and `B = (n + 1) s P - (1 - s²) P'`, the
/// acceleration is `c [x A, y A, r B] / r^(n+3)`. Differentiating with
/// `ds/dx = -s x / r²`, `ds/dy = -s y / r²` and `ds/dz = (1 - s²) / r` gives the
/// entries below; the matrix is symmetric and trace-free because the
/// acceleration is the gradient of a harmonic potential.
fn zonal_degree_gradient(
    position_km: Vector3<f64>,
    r_mag: f64,
    s: f64,
    degree: u8,
    mu_km3_s2: f64,
    re_km: f64,
    coefficient: f64,
) -> Matrix3<f64> {
    let degree_i32 = i32::from(degree);
    let n = f64::from(degree);
    let (p, dp) = legendre_and_derivative(degree, s);
    let ddp = legendre_second_derivative(degree, s);
    let one_minus_s2 = 1.0 - s * s;
    let a = (n + 1.0) * p + s * dp;
    let da = (n + 2.0) * dp + s * ddp;
    let b = (n + 1.0) * s * p - one_minus_s2 * dp;
    let db = (n + 1.0) * p + (n + 3.0) * s * dp - one_minus_s2 * ddp;

    let scale = mu_km3_s2 * coefficient * powi(re_km, degree_i32) / powi(r_mag, degree_i32 + 3);
    let (x, y) = (position_km.x / r_mag, position_km.y / r_mag);
    // In-plane block: A on the diagonal plus (x_i x_j / r²) * xy_cross.
    let xy_cross = -(s * da + (n + 3.0) * a);
    // Coupling of the equatorial components with z.
    let xz = one_minus_s2 * da - (n + 3.0) * s * a;
    let zz = one_minus_s2 * db - (n + 2.0) * s * b;
    Matrix3::new(
        a + x * x * xy_cross,
        x * y * xy_cross,
        x * xz,
        x * y * xy_cross,
        a + y * y * xy_cross,
        y * xz,
        x * xz,
        y * xz,
        zz,
    ) * scale
}

fn legendre_second_derivative<T: ForceScalar>(degree: u8, s: T) -> T {
    let s2 = s * s;
    match degree {
        2 => T::from(3.0),
        3 => T::from(15.0) * s,
        4 => (T::from(105.0) * s2 - T::from(15.0)) / T::from(2.0),
        5 => (T::from(315.0) * s2 * s - T::from(105.0) * s) / T::from(2.0),
        6 => (T::from(3465.0) * s2 * s2 - T::from(1890.0) * s2 + T::from(105.0)) / T::from(8.0),
        _ => T::from(0.0),
    }
}

fn legendre_and_derivative<T: ForceScalar>(degree: u8, s: T) -> (T, T) {
    let s2 = s * s;
    match degree {
        2 => (
            (T::from(3.0) * s2 - T::from(1.0)) / T::from(2.0),
            T::from(3.0) * s,
        ),
        3 => (
            (T::from(5.0) * s2 * s - T::from(3.0) * s) / T::from(2.0),
            (T::from(15.0) * s2 - T::from(3.0)) / T::from(2.0),
        ),
        4 => (
            (T::from(35.0) * s2 * s2 - T::from(30.0) * s2 + T::from(3.0)) / T::from(8.0),
            (T::from(35.0) * s2 * s - T::from(15.0) * s) / T::from(2.0),
        ),
        5 => (
            (T::from(63.0) * s2 * s2 * s - T::from(70.0) * s2 * s + T::from(15.0) * s)
                / T::from(8.0),
            (T::from(315.0) * s2 * s2 - T::from(210.0) * s2 + T::from(15.0)) / T::from(8.0),
        ),
        6 => (
            (T::from(231.0) * s2 * s2 * s2 - T::from(315.0) * s2 * s2 + T::from(105.0) * s2
                - T::from(5.0))
                / T::from(16.0),
            (T::from(693.0) * s2 * s2 * s - T::from(630.0) * s2 * s + T::from(105.0) * s)
                / T::from(8.0),
        ),
        _ => (T::from(0.0), T::from(0.0)),
    }
}

#[cfg(test)]
mod tests {
    //! Clean-room validation anchors:
    //!
    //! The expected accelerations below are fixed values evaluated from the
    //! closed-form zonal equations in Montenbruck & Gill, section 3.2, and
    //! Vallado, section 8.7, at the stated Cartesian point. They are not
    //! generated from the implementation under test. The J3..J6 constants are
    //! unnormalized EGM96 values from the published model coefficients.

    use super::*;

    fn one_degree(degree: u8) -> ZonalGravity {
        let mut degrees = ZonalDegrees::NONE;
        match degree {
            2 => degrees.j2 = true,
            3 => degrees.j3 = true,
            4 => degrees.j4 = true,
            5 => degrees.j5 = true,
            6 => degrees.j6 = true,
            _ => unreachable!("test degree is in 2..=6"),
        }
        ZonalGravity {
            degrees,
            ..ZonalGravity::default()
        }
    }

    fn test_state() -> CartesianState {
        CartesianState::new(0.0, [7000.0, -1210.0, 1300.0], [0.0, 0.0, 0.0])
    }

    fn assert_close_vector(actual: Vector3<f64>, expected: [f64; 3], tolerance: f64) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() <= tolerance,
                "axis {axis}: actual={} expected={}",
                actual[axis],
                expected[axis]
            );
        }
    }

    #[test]
    fn coefficients_pin_published_egm96_values() {
        let coefficients = ZonalCoefficients::default();
        assert_eq!(
            coefficients.j3.to_bits(),
            (-2.532_656_485_332_235_5e-6_f64).to_bits()
        );
        assert_eq!(
            coefficients.j4.to_bits(),
            (-1.619_621_591_367e-6_f64).to_bits()
        );
        assert_eq!(
            coefficients.j5.to_bits(),
            (-2.272_960_828_686_982e-7_f64).to_bits()
        );
        assert_eq!(
            coefficients.j6.to_bits(),
            5.406_812_391_070_848e-7_f64.to_bits()
        );
    }

    #[test]
    fn each_degree_matches_closed_form_reference_value() {
        let expected = [
            [
                -7.863_322_262_469_1e-6,
                1.359_231_419_655_373e-6,
                -4.945_691_390_909_161e-6,
            ],
            [
                1.613_036_665_014_226_3e-8,
                -2.788_249_092_381_734e-9,
                -1.376_534_176_925_069_8e-8,
            ],
            [
                -7.779_765_177_631_29e-9,
                1.344_787_980_704_837e-9,
                -1.084_371_965_506_775_4e-8,
            ],
            [
                -1.736_874_053_306_558_4e-9,
                3.002_310_863_572_765e-10,
                6.722_489_204_891_498e-10,
            ],
            [
                -9.402_407_445_840_708e-10,
                1.625_273_287_066_751e-10,
                -3.939_169_694_358_007e-9,
            ],
        ];

        for (idx, degree) in (2_u8..=6).enumerate() {
            let actual = one_degree(degree)
                .acceleration(&test_state(), &PropagationContext::default())
                .expect("zonal acceleration");
            assert_close_vector(actual, expected[idx], 1.0e-20);
        }
    }

    #[test]
    fn j3_has_odd_zonal_north_south_signature() {
        let gravity = one_degree(3);
        let north = CartesianState::new(0.0, [7000.0, 0.0, 1300.0], [0.0, 0.0, 0.0]);
        let south = CartesianState::new(0.0, [7000.0, 0.0, -1300.0], [0.0, 0.0, 0.0]);
        let north_accel = gravity
            .acceleration(&north, &PropagationContext::default())
            .expect("north acceleration");
        let south_accel = gravity
            .acceleration(&south, &PropagationContext::default())
            .expect("south acceleration");

        assert!((north_accel.x + south_accel.x).abs() < 1.0e-22);
        assert_eq!(north_accel.y, 0.0);
        assert_eq!(south_accel.y, 0.0);
        assert!((north_accel.z - south_accel.z).abs() < 1.0e-22);
        assert!(north_accel.z < 0.0);
        assert!(south_accel.z < 0.0);
    }

    #[test]
    fn gps_radius_zonal_acceleration_uses_repeated_multiplication_not_libm_pow() {
        let gravity = ZonalGravity::earth_j2_through_j6();
        let gps_states = [
            CartesianState::new(
                0.0,
                [
                    f64::from_bits(0x40d9_9895_1b60_cb80),
                    f64::from_bits(0xc0a7_8c07_be3e_ac02),
                    f64::from_bits(0xc095_7c85_1e72_ed5b),
                ],
                [
                    f64::from_bits(0x3fda_c379_299f_0760),
                    f64::from_bits(0x4001_6383_e845_e6bf),
                    f64::from_bits(0x4009_a318_e233_5fb1),
                ],
            ),
            CartesianState::new(0.0, [15_000.0, -18_000.0, 12_500.0], [0.0, 0.0, 0.0]),
        ];

        let mut saw_pow_ulp_difference = false;
        for exponent in 4_i32..=9 {
            let ulps = powi(RE_EARTH, exponent)
                .to_bits()
                .abs_diff(libm::pow(RE_EARTH, f64::from(exponent)).to_bits());
            if ulps > 0 {
                assert!(
                    ulps <= 2,
                    "unexpected ULP spread for RE_EARTH^{exponent}: {ulps}"
                );
                saw_pow_ulp_difference = true;
            }
        }
        assert!(
            saw_pow_ulp_difference,
            "RE_EARTH^n for n in 4..=9 should show the repeated-multiplication vs libm::pow difference"
        );

        let eval_zonal = |state: &CartesianState, power: fn(f64, i32) -> f64| -> Vector3<f64> {
            let r_mag = state.position_km.norm_squared().sqrt();
            let s = state.position_km.z / r_mag;
            let mut sum = Vector3::zeros();
            for degree in 2_u8..=6 {
                let n_i32 = i32::from(degree);
                let n = f64::from(degree);
                let (p, dp) = legendre_and_derivative(degree, s);
                let common = gravity.mu_km3_s2
                    * gravity.coefficients.get(degree)
                    * power(gravity.re_km, n_i32);
                let xy_bracket = (n + 1.0) * p + s * dp;
                let z_bracket = (n + 1.0) * s * p - (1.0 - s * s) * dp;
                let xy_scale = common / power(r_mag, n_i32 + 3);
                let z_scale = common / power(r_mag, n_i32 + 2);
                sum += Vector3::new(
                    xy_scale * state.position_km.x * xy_bracket,
                    xy_scale * state.position_km.y * xy_bracket,
                    z_scale * z_bracket,
                );
            }
            sum
        };

        let eval_gradient = |state: &CartesianState, power: fn(f64, i32) -> f64| -> Matrix3<f64> {
            let r_mag = state.position_km.norm_squared().sqrt();
            let s = state.position_km.z / r_mag;
            let (x, y) = (state.position_km.x / r_mag, state.position_km.y / r_mag);
            let mut sum = Matrix3::zeros();
            for degree in 2_u8..=6 {
                let n_i32 = i32::from(degree);
                let n = f64::from(degree);
                let (p, dp) = legendre_and_derivative(degree, s);
                let ddp = legendre_second_derivative(degree, s);
                let one_minus_s2 = 1.0 - s * s;
                let a = (n + 1.0) * p + s * dp;
                let da = (n + 2.0) * dp + s * ddp;
                let b = (n + 1.0) * s * p - one_minus_s2 * dp;
                let db = (n + 1.0) * p + (n + 3.0) * s * dp - one_minus_s2 * ddp;
                let scale = gravity.mu_km3_s2
                    * gravity.coefficients.get(degree)
                    * power(gravity.re_km, n_i32)
                    / power(r_mag, n_i32 + 3);
                let xy_cross = -(s * da + (n + 3.0) * a);
                let xz = one_minus_s2 * da - (n + 3.0) * s * a;
                let zz = one_minus_s2 * db - (n + 2.0) * s * b;
                sum += Matrix3::new(
                    a + x * x * xy_cross,
                    x * y * xy_cross,
                    x * xz,
                    x * y * xy_cross,
                    a + y * y * xy_cross,
                    y * xz,
                    x * xz,
                    y * xz,
                    zz,
                ) * scale;
            }
            sum
        };

        for state in &gps_states {
            let actual = gravity
                .acceleration(state, &PropagationContext::default())
                .expect("zonal acceleration");
            let expected = eval_zonal(state, powi);
            let libm_pow_value = eval_zonal(state, |base, exp| libm::pow(base, f64::from(exp)));

            for axis in 0..3 {
                assert_eq!(
                    actual[axis].to_bits(),
                    expected[axis].to_bits(),
                    "axis {axis} must equal repeated-multiplication helper bit-for-bit"
                );
            }
            assert_ne!(
                [actual.x.to_bits(), actual.y.to_bits(), actual.z.to_bits()],
                [
                    libm_pow_value.x.to_bits(),
                    libm_pow_value.y.to_bits(),
                    libm_pow_value.z.to_bits(),
                ],
                "libm::pow diverges from repeated multiplication at GPS radius"
            );

            let actual_grad = gravity
                .acceleration_partials(&[], state, &PropagationContext::default())
                .expect("zonal partials")
                .wrt_position;
            let expected_grad = eval_gradient(state, powi);
            let libm_pow_grad = eval_gradient(state, |base, exp| libm::pow(base, f64::from(exp)));

            for idx in 0..9 {
                assert_eq!(
                    actual_grad.as_slice()[idx].to_bits(),
                    expected_grad.as_slice()[idx].to_bits(),
                    "gradient entry {idx} must equal repeated-multiplication helper bit-for-bit"
                );
            }
            assert_ne!(
                actual_grad
                    .as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                libm_pow_grad
                    .as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "libm::pow gradient diverges from repeated multiplication at GPS radius"
            );
        }
    }
}
