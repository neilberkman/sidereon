//! GPS and QZSS civilian broadcast propagation in Earth-fixed coordinates.

use super::{
    non_finite, validate_cnav_rates, validate_constants, validate_elements, validate_orbit_state,
    validate_positive, ClockOffset, ClockPolynomial, CnavRates, ConstellationConstants,
    KeplerianElements, OrbitState, SatelliteState,
};
use crate::astro::constants::physics::SPEED_OF_LIGHT_M_S;
use crate::astro::math::{
    ad::ScaledF64,
    dual::Dual,
    dyadic::{evaluate_quadratic, round_binary64, scale_exact, BINARY64_SHIFT},
    fast_math::linear_combination_3,
    kepler::{elliptic_eccentric_to_true, elliptic_mean_to_eccentric},
};
use crate::error::Result;
use crate::validate;
use num_bigint::BigInt;

pub(super) struct Orbit {
    pub orbit: OrbitState,
    scaled_velocity: [f64; 3],
    velocity_exponent: i32,
}

/// Orekit `GNSSPropagator.propagateInEcef`, through the first time derivative.
pub(super) fn propagate(
    elements: &KeplerianElements,
    rates: &CnavRates,
    consts: &ConstellationConstants,
    tk: f64,
) -> Result<Orbit> {
    propagate_with_mean_motion(elements, rates, consts, tk, false)
}

pub(super) fn propagate_with_mean_motion(
    elements: &KeplerianElements,
    rates: &CnavRates,
    consts: &ConstellationConstants,
    tk: f64,
    instantaneous_mean_motion: bool,
) -> Result<Orbit> {
    validate_elements(elements)?;
    validate_cnav_rates(rates)?;
    validate_constants(consts)?;
    validate::finite(tk, "tk").map_err(non_finite)?;

    let propagate = |exponent| {
        propagate_scaled(
            elements,
            rates,
            consts,
            tk,
            exponent,
            instantaneous_mean_motion,
        )
    };
    let mut propagated = propagate(0)?;
    validate_orbit_state(&propagated.orbit)?;
    // Every time derivative is linear in the time seed. A smaller seed gives
    // derivative intermediates more exponent range while preserving the orbit values.
    for exponent in [4, 32, 256, 1022] {
        if propagated.scaled_velocity.into_iter().all(f64::is_finite) {
            break;
        }
        propagated = propagate(exponent)?;
    }
    Ok(propagated)
}

fn propagate_scaled(
    elements: &KeplerianElements,
    rates: &CnavRates,
    consts: &ConstellationConstants,
    tk: f64,
    velocity_exponent: i32,
    instantaneous_mean_motion: bool,
) -> Result<Orbit> {
    let time = Dual::new(tk, libm::ldexp(1.0, -velocity_exponent));
    let a0 = elements.sqrt_a * elements.sqrt_a;
    let a = (time * rates.adot_m_s).offset(a0);
    validate_positive(a.v, "orbit.a")?;
    let gm_over_a = consts.gm_m3_s2 / a0;
    let n0 = if gm_over_a.is_finite() {
        gm_over_a.sqrt() / a0
    } else {
        consts.gm_m3_s2.sqrt() / elements.sqrt_a / a0
    };
    let delta_n = (time * (rates.delta_n0_dot_rad_s2 * 0.5)).offset(elements.delta_n);
    let (n0, n) = if instantaneous_mean_motion {
        // ISRO-NAVIC-ICD-SPS-L1-1.0 Appendix A evaluates n0 with a(t).
        let mean_motion = (consts.gm_m3_s2 / a.v).sqrt() / a.v;
        let derivative = -1.5 * mean_motion * (a.d / a.v);
        (mean_motion, delta_n + Dual::new(mean_motion, derivative))
    } else {
        (n0, delta_n.offset(n0))
    };
    let mk = (time * n).offset(elements.m0);
    let eccentric = elliptic_mean_to_eccentric(elements.e, mk);
    let (sin_e, cos_e) = eccentric.sin_cos();
    let nu = elliptic_eccentric_to_true(elements.e, eccentric);

    let phi = nu.offset(elements.omega);
    let double_phi = phi * 2.0;
    let (s2, c2) = if double_phi.v.is_finite() {
        double_phi.sin_cos()
    } else {
        let (sin, cos) = phi.sin_cos();
        (sin * cos * 2.0, (cos - sin) * (cos + sin))
    };
    let du = c2 * elements.cuc + s2 * elements.cus;
    let dr = c2 * elements.crc + s2 * elements.crs;
    let di = c2 * elements.cic + s2 * elements.cis;
    let u = phi + du;
    let r = (cos_e * -elements.e).offset(1.0) * a + dr;
    let i = (time * elements.idot).offset(elements.i0) + di;
    let (sin_u, cos_u) = u.sin_cos();
    let (sin_i, cos_i) = i.sin_cos();
    let xp = cos_u * r;
    let yp = sin_u * r;
    let omega_e = consts.omega_e_rad_s;
    let omega_k = (time * (elements.omega_dot - omega_e))
        .offset(elements.omega0 - omega_e * elements.toe_sow);
    let (sin_o, cos_o) = omega_k.sin_cos();
    let x = xp * cos_o - (yp * sin_o) * cos_i;
    let y = xp * sin_o + (yp * cos_o) * cos_i;
    let z = yp * sin_i;

    Ok(Orbit {
        orbit: OrbitState {
            a: a.v,
            n0,
            n: n.v,
            tk,
            mk: mk.v,
            eccentric_anomaly: eccentric.v,
            kepler_iterations: 2,
            sin_e: sin_e.v,
            cos_e: cos_e.v,
            nu: nu.v,
            phi: phi.v,
            s2: s2.v,
            c2: c2.v,
            du: du.v,
            dr: dr.v,
            di: di.v,
            u: u.v,
            r: r.v,
            i: i.v,
            xp: xp.v,
            yp: yp.v,
            omega_k: omega_k.v,
            x_m: x.v,
            y_m: y.v,
            z_m: z.v,
        },
        scaled_velocity: [x.d, y.d, z.d],
        velocity_exponent,
    })
}

impl Orbit {
    pub(super) fn velocity(&self) -> [f64; 3] {
        if self.velocity_exponent == 0 {
            self.scaled_velocity
        } else {
            self.scaled_velocity
                .map(|component| libm::ldexp(component, self.velocity_exponent))
        }
    }

    /// Orekit `ClockCorrectionsProvider` on the Earth-fixed state.
    pub(super) fn with_clock(self, clock: &ClockPolynomial, dt: f64, tgd_s: f64) -> SatelliteState {
        let orbit = self.orbit;
        let [vx, vy, vz] = self.velocity();
        let dot = linear_combination_3(orbit.x_m, vx, orbit.y_m, vy, orbit.z_m, vz);
        let c_squared = SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S;
        let scaled = ScaledF64::from_f64;
        let mut dt_rel_s = -2.0 * dot / c_squared;
        if !dt_rel_s.is_finite() {
            let [vx, vy, vz] = self
                .scaled_velocity
                .map(|component| ScaledF64::from_scaled(component, self.velocity_exponent));
            let dot = ScaledF64::lincomb_slice([
                (scaled(orbit.x_m), vx),
                (scaled(orbit.y_m), vy),
                (scaled(orbit.z_m), vz),
            ]);
            dt_rel_s = dot.mul(scaled(-2.0)).div(scaled(c_squared)).to_f64();
        }
        self.with_relativistic_correction(clock, dt, tgd_s, dt_rel_s)
    }

    pub(super) fn with_relativistic_correction(
        self,
        clock: &ClockPolynomial,
        dt: f64,
        tgd_s: f64,
        dt_rel_s: f64,
    ) -> SatelliteState {
        let mut dt_clock_poly_s = clock.af0 + dt * (clock.af1 + dt * clock.af2);
        if !dt_clock_poly_s.is_finite() {
            dt_clock_poly_s =
                evaluate_quadratic(dt, clock.af0, clock.af1, clock.af2).unwrap_or(f64::NAN);
        }
        let mut dt_clock_total_s = dt_clock_poly_s + dt_rel_s - tgd_s;
        if !dt_clock_total_s.is_finite() && dt_clock_poly_s.is_finite() && dt_rel_s.is_finite() {
            let exact = |term| scale_exact(BigInt::from(1), term).expect("finite clock term");
            let sum = exact(dt_clock_poly_s) + exact(dt_rel_s) - exact(tgd_s);
            dt_clock_total_s = round_binary64(&sum, BINARY64_SHIFT);
        }
        SatelliteState {
            orbit: self.orbit,
            clock: ClockOffset {
                dt_clock_poly_s,
                dt_rel_s,
                tgd_s,
                dt_clock_total_s,
            },
        }
    }
}
