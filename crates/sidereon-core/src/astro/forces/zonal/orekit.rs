//! Zonal terms of the Holmes–Featherstone spherical gradient and Hessian.

use super::super::geopotential::{
    fill_sectoral, fill_split_powers, HOLMES_FEATHERSTONE_SCALING_EXPONENT,
};
use super::ZonalGravity;
use crate::astro::error::PropagationError;
use crate::astro::math::fast_math::scalb;

const DEGREE: usize = 6;

impl ZonalGravity {
    /// Zonal acceleration in m/s² and its position Jacobian at an inertial
    /// position in metres, in Orekit's Holmes–Featherstone arithmetic.
    pub(crate) fn acceleration_and_position_partials_si(
        &self,
        position_m: [f64; 3],
    ) -> Result<([f64; 3], [[f64; 3]; 3]), PropagationError> {
        let [x, y, z] = position_m;
        let rho2 = x * x + y * y;
        let rho = rho2.sqrt();
        let r2 = rho2 + z * z;
        let r = r2.sqrt();
        let u = rho / r;
        let t = z / r;
        let t_over_u = z / rho;
        let u2 = u * u;
        let mut powers = [0.0; DEGREE + 1];
        fill_split_powers(&mut powers, self.re_km * 1000.0 / r);
        let mut sectoral = [0.0; DEGREE + 1];
        fill_sectoral(&mut sectoral);
        let mut plus_two = [0.0; DEGREE + 1];
        let mut plus_one = [0.0; DEGREE + 1];
        let mut current = [0.0; DEGREE + 1];
        let mut derivative_plus_one = [0.0; DEGREE + 1];
        let mut derivative = [0.0; DEGREE + 1];
        let mut second = [0.0; DEGREE + 1];

        for m in (0..=DEGREE).rev() {
            let j = if m == 0 { 2.0 } else { 1.0 };
            if m >= 2 {
                current[m] = sectoral[m];
                derivative[m] = m as f64 * t_over_u * current[m];
                second[m] = m as f64 * (t_over_u * derivative[m] - current[m] / u2);
            }
            for n in 2.max(m + 1)..=DEGREE {
                let f = ((n - m) * (n + m + 1)) as f64;
                let g = (2 * (m + 1)) as f64 / (j * f).sqrt();
                let h = (((n + m + 2) * (n - m - 1)) as f64 / (j * f)).sqrt();
                let e = (f / j).sqrt();
                current[n] = g * t * plus_one[n] - h * u2 * plus_two[n];
                derivative[n] = m as f64 * t_over_u * current[n] - e * u * plus_one[n];
                second[n] = m as f64 * (t_over_u * derivative[n] - current[n] / u2)
                    - e * u * derivative_plus_one[n];
            }
            if m > 0 {
                std::mem::swap(&mut plus_two, &mut plus_one);
                std::mem::swap(&mut plus_one, &mut current);
                std::mem::swap(&mut derivative_plus_one, &mut derivative);
            }
        }
        let mut potential = 0.0;
        let mut radial = 0.0;
        let mut polar = 0.0;
        let mut rr = 0.0;
        let mut rp = 0.0;
        let mut pp = 0.0;
        for n in 2..=DEGREE {
            let c = if self.degrees.is_active(n as u8) {
                -self.coefficients.get(n as u8) / ((2 * n + 1) as f64).sqrt()
            } else {
                0.0
            };
            let q = powers[n] * c;
            let n_over_r = n as f64 / r;
            let n_n1_over_r2 = n_over_r * (n + 1) as f64 / r;
            let c0 = current[n] * q;
            let c1 = derivative[n] * q;
            let c2 = second[n] * q;
            potential += c0;
            radial -= n_over_r * c0;
            polar += c1;
            rr += n_n1_over_r2 * c0;
            rp -= n_over_r * c1;
            pp += c2;
        }
        let unscale = |v| scalb(v, HOLMES_FEATHERSTONE_SCALING_EXPONENT);
        let mu_over_r = self.mu_km3_s2 * 1.0e9 / r;
        let potential = unscale(potential) * mu_over_r;
        let gr = mu_over_r * unscale(radial) - potential / r;
        let gp = unscale(polar) * mu_over_r;
        let rr = mu_over_r * unscale(rr) - 2.0 * gr / r;
        let rp = mu_over_r * unscale(rp) - gp / r;
        let pp = unscale(pp) * mu_over_r;

        let dr = [x / r, y / r, z / r];
        let dp = [x * z / (rho * r2), y * z / (rho * r2), -rho / r2];
        let acceleration = std::array::from_fn(|i| gr * dr[i] + gp * dp[i]);
        let [xr3, yr3, zr3] = dr.map(|value| value / r2);
        let r_hessian = [
            [y * yr3 + z * zr3, 0.0, 0.0],
            [-x * yr3, x * xr3 + z * zr3, 0.0],
            [-z * xr3, -y * zr3, x * xr3 + y * yr3],
        ];
        let rho_r2 = rho * r2;
        let rho2_r2 = rho * rho_r2;
        let rho_r4 = rho_r2 * r2;
        let rho3_r4 = rho_r4 * rho2;
        let r2_plus_twice_rho2 = 3.0 * rho2 + z * z;
        let phi_hessian = [
            [
                z * (rho2_r2 - x * x * r2_plus_twice_rho2) / rho3_r4,
                0.0,
                0.0,
            ],
            [
                -x * y * z * r2_plus_twice_rho2 / rho3_r4,
                z * (rho2_r2 - y * y * r2_plus_twice_rho2) / rho3_r4,
                0.0,
            ],
            [
                x * (rho2 - z * z) / rho_r4,
                y * (rho2 - z * z) / rho_r4,
                2.0 * rho * zr3 / r,
            ],
        ];
        let mut hessian = [[0.0; 3]; 3];
        for row in 0..3 {
            for column in 0..=row {
                let hj_r = rr * dr[column] + rp * dp[column];
                let hj_p = rp * dr[column] + pp * dp[column];
                let rotated = dr[row] * hj_r + dp[row] * hj_p;
                let correction = gr * r_hessian[row][column] + gp * phi_hessian[row][column];
                hessian[row][column] = rotated + correction;
                hessian[column][row] = hessian[row][column];
            }
        }
        if acceleration
            .iter()
            .chain(hessian.iter().flatten())
            .all(|x| x.is_finite())
        {
            Ok((acceleration, hessian))
        } else {
            Err(PropagationError::NumericalFailure(
                "SI zonal gravity".into(),
            ))
        }
    }
}
