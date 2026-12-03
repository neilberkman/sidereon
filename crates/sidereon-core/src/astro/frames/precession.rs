//! IAU 2006 precession and the ICRS-to-J2000 frame bias.

use crate::astro::constants::time::{DAYS_PER_JULIAN_CENTURY, J2000_JD};
use crate::astro::constants::units::ARCSEC_TO_RAD;
use crate::astro::math::ad::Grad;
use crate::astro::math::angles::reduce_polynomial;
use crate::astro::math::fast_math;
use crate::astro::math::mat3::Mat3;
use crate::astro::math::rotation::{FieldRotation, Rotation};

/// Error returned when public precession inputs are outside the valid domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PrecessionError {
    /// A precession input was non-finite or otherwise invalid.
    #[error("invalid precession {field}: {reason}")]
    InvalidInput {
        /// Static label identifying the failed validation target: `jd_tdb` for a non-finite
        /// input or `precession_matrix` for a non-finite computed component.
        field: &'static str,
        /// Static validation detail: `must be finite` for a non-finite TDB Julian date or
        /// `components must be finite` for a non-finite matrix component.
        reason: &'static str,
    },
}

fn invalid_input(field: &'static str, reason: &'static str) -> PrecessionError {
    PrecessionError::InvalidInput { field, reason }
}

fn validate_finite(field: &'static str, value: f64) -> Result<(), PrecessionError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(invalid_input(field, "must be finite"))
    }
}

fn validate_mat3(field: &'static str, mat: Mat3) -> Result<Mat3, PrecessionError> {
    if mat.iter().flatten().all(|value| value.is_finite()) {
        Ok(mat)
    } else {
        Err(invalid_input(field, "components must be finite"))
    }
}

// ---------------------------------------------------------------------------
// Precession matrix (IAU 2006)
// ---------------------------------------------------------------------------

/// Compute the 3x3 precession rotation matrix for the given TDB Julian date,
/// using the IAU 2006 Fukushima-Williams parameterisation.
pub fn compute_skyfield_precession_matrix(jd_tdb: f64) -> Result<Mat3, PrecessionError> {
    validate_finite("jd_tdb", jd_tdb)?;
    validate_mat3(
        "precession_matrix",
        compute_skyfield_precession_matrix_unchecked(jd_tdb),
    )
}

pub(crate) fn compute_skyfield_precession_matrix_unchecked(jd_tdb: f64) -> Mat3 {
    const EPS0_ARCSEC: f64 = 84381.406;

    let t = (jd_tdb - J2000_JD) / DAYS_PER_JULIAN_CENTURY;

    let psia = ((((-0.0000000951 * t + 0.000132851) * t - 0.00114045) * t - 1.0790069) * t
        + 5038.481507)
        * t;

    let omegaa =
        ((((0.0000003337 * t - 0.000000467) * t - 0.00772503) * t + 0.0512623) * t - 0.025754) * t
            + EPS0_ARCSEC;

    let chia = ((((-0.0000000560 * t + 0.000170663) * t - 0.00121197) * t - 2.3814292) * t
        + 10.556403)
        * t;

    let eps0 = EPS0_ARCSEC * ARCSEC_TO_RAD;
    let psia_rad = psia * ARCSEC_TO_RAD;
    let omegaa_rad = omegaa * ARCSEC_TO_RAD;
    let chia_rad = chia * ARCSEC_TO_RAD;

    let sa = libm::sin(eps0);
    let ca = libm::cos(eps0);
    let sb = libm::sin(-psia_rad);
    let cb = libm::cos(-psia_rad);
    let sc = libm::sin(-omegaa_rad);
    let cc = libm::cos(-omegaa_rad);
    let sd = libm::sin(chia_rad);
    let cd = libm::cos(chia_rad);

    [
        [
            cd * cb - sb * sd * cc,
            cd * sb * ca + sd * cc * cb * ca - sa * sd * sc,
            cd * sb * sa + sd * cc * cb * sa + ca * sd * sc,
        ],
        [
            -sd * cb - sb * cd * cc,
            -sd * sb * ca + cd * cc * cb * ca - sa * cd * sc,
            -sd * sb * sa + cd * cc * cb * sa + ca * cd * sc,
        ],
        [sb * sc, -sc * cb * ca - sa * cc, -sc * cb * sa + cc * ca],
    ]
}

// ---------------------------------------------------------------------------
// ICRS-to-J2000 frame bias matrix
// ---------------------------------------------------------------------------

/// Build the Skyfield ICRS-to-J2000 frame bias rotation matrix.
///
/// This accounts for the small offset between the ICRS axes and the mean
/// J2000.0 dynamical frame, using the rounded bias angles xi_0, eta_0 and da_0.
pub fn build_icrs_to_j2000() -> Mat3 {
    let xi0 = -0.0166170 * ARCSEC_TO_RAD;
    let eta0 = -0.0068192 * ARCSEC_TO_RAD;
    let da0 = -0.01460 * ARCSEC_TO_RAD;

    let yx = -da0;
    let zx = xi0;
    let xy = da0;
    let zy = eta0;
    let xz = -xi0;
    let yz = -eta0;

    [
        [1.0 - 0.5 * (yx * yx + zx * zx), xy, xz],
        [yx, 1.0 - 0.5 * (yx * yx + zy * zy), yz],
        [zx, zy, 1.0 - 0.5 * (zy * zy + zx * zx)],
    ]
}

/// GCRF to EME2000, with the longitude bias projected onto the mean equator.
fn eme2000_bias() -> Rotation {
    let epsilon = 84_381.448 * ARCSEC_TO_RAD;
    let xi = (-0.041775 * ARCSEC_TO_RAD) * fast_math::sin(epsilon);
    let eta = -0.0068192 * ARCSEC_TO_RAD;
    let alpha = -0.0146 * ARCSEC_TO_RAD;
    Rotation::axis(0, -eta).compose(Rotation::axis(1, xi).compose(Rotation::axis(2, alpha)))
}

/// EME2000 to mean of date, IERS 2010 equations 5.39 and 5.40.
fn mean_of_date_precession(tt_centuries: f64) -> Rotation {
    const EPSILON_0: f64 = 84_381.406 * ARCSEC_TO_RAD;
    let polynomial = |arcseconds: [f64; 6]| {
        let [c0, c1, c2, c3, c4, c5] = arcseconds.map(|c| c * ARCSEC_TO_RAD);
        let value = ((((c5 * tt_centuries + c4) * tt_centuries + c3) * tt_centuries + c2)
            * tt_centuries
            + c1)
            * tt_centuries
            + c0;
        if value.is_finite() || !tt_centuries.is_finite() {
            value
        } else {
            reduce_polynomial(tt_centuries, &arcseconds, 1_296_000) * ARCSEC_TO_RAD
        }
    };
    let psi = polynomial([
        0.0,
        5038.481507,
        -1.0790069,
        -0.00114045,
        0.000132851,
        -0.0000000951,
    ]);
    let omega = polynomial([
        84_381.406,
        -0.025754,
        0.0512623,
        -0.00772503,
        -0.000000467,
        0.0000003337,
    ]);
    let chi = polynomial([
        0.0,
        10.556403,
        -2.3814292,
        -0.00121197,
        0.000170663,
        -0.0000000560,
    ]);

    Rotation::axis(2, chi)
        .compose(Rotation::axis(0, -omega))
        .compose(Rotation::axis(2, -psi))
        .compose(Rotation::axis(0, EPSILON_0))
}

/// Rotation from GCRF to mean of date before resolving either direction.
pub(crate) fn mean_of_date_rotation(tt_centuries: f64) -> Rotation {
    Rotation::IDENTITY
        .compose(mean_of_date_precession(tt_centuries))
        .compose(eme2000_bias())
}

/// Forward-mode counterpart of [`mean_of_date_precession`].
fn mean_of_date_precession_field<const N: usize>(tt_centuries: Grad<N>) -> FieldRotation<N> {
    const EPSILON_0: f64 = 84_381.406 * ARCSEC_TO_RAD;
    let radians = |arcseconds: [f64; 6]| arcseconds.map(|coefficient| coefficient * ARCSEC_TO_RAD);
    let polynomial = |coefficients: [f64; 6]| {
        let [c0, c1, c2, c3, c4, c5] = coefficients;
        tt_centuries
            .mul_f64(c5)
            .add_f64(c4)
            .mul(tt_centuries)
            .add_f64(c3)
            .mul(tt_centuries)
            .add_f64(c2)
            .mul(tt_centuries)
            .add_f64(c1)
            .mul(tt_centuries)
            .add_f64(c0)
    };
    let psi = polynomial(radians([
        0.0,
        5038.481507,
        -1.0790069,
        -0.00114045,
        0.000132851,
        -0.0000000951,
    ]));
    let omega = polynomial(radians([
        84_381.406,
        -0.025754,
        0.0512623,
        -0.00772503,
        -0.000000467,
        0.0000003337,
    ]));
    let chi = polynomial(radians([
        0.0,
        10.556403,
        -2.3814292,
        -0.00121197,
        0.000170663,
        -0.0000000560,
    ]));

    FieldRotation::axis(2, chi)
        .compose(FieldRotation::axis(0, omega.negate()))
        .compose(FieldRotation::axis(2, psi.negate()))
        .compose(FieldRotation::from_rotation(Rotation::axis(0, EPSILON_0)))
}

/// Forward-mode counterpart of [`mean_of_date_rotation`].
pub(crate) fn mean_of_date_rotation_field<const N: usize>(
    tt_centuries: Grad<N>,
) -> FieldRotation<N> {
    FieldRotation::IDENTITY
        .compose(mean_of_date_precession_field(tt_centuries))
        .compose(FieldRotation::from_rotation(eme2000_bias()))
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests {
    use super::*;

    #[test]
    fn eme2000_bias_and_precession_match_orekit() {
        use crate::astro::constants::time::SECONDS_PER_DAY;

        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/bodies/sun_moon_gcrs_orekit.json"
        ))
        .unwrap();
        let bits = |value: &serde_json::Value| {
            u64::from_str_radix(value.as_str().unwrap().strip_prefix("0x").unwrap(), 16).unwrap()
        };
        let check = |rotation: Rotation,
                     oracle_matrix: &serde_json::Value,
                     oracle_vectors: &serde_json::Value| {
            for (i, row) in rotation.matrix().iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        bits(&oracle_matrix[i][j]),
                        "matrix [{i}][{j}]"
                    );
                }
            }
            for (i, vector) in fixture["vectors"].as_array().unwrap().iter().enumerate() {
                let input = std::array::from_fn(|j| f64::from_bits(bits(&vector[j])));
                for (j, value) in rotation.apply(input).iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        bits(&oracle_vectors[i][j]),
                        "vector [{i}][{j}]"
                    );
                }
            }
        };

        let to_parent =
            |r: Rotation| Rotation::IDENTITY.compose(Rotation::IDENTITY.compose(r).revert());
        check(
            to_parent(eme2000_bias()),
            &fixture["eme2000_to_gcrf_matrix"],
            &fixture["eme2000_to_gcrf"],
        );
        for epoch in fixture["epochs"].as_array().unwrap() {
            let tt = f64::from_bits(bits(&epoch["tt_seconds"]));
            let t = tt * (1.0 / (DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY));
            check(
                to_parent(mean_of_date_precession(t)),
                &epoch["mod_to_eme2000_matrix"],
                &epoch["mod_to_eme2000"],
            );
        }
    }
}
