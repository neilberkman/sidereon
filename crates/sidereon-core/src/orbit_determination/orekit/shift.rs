//! Keplerian Cartesian state shifting in forward-mode `Grad` arithmetic.
//!
//! Follows Orekit 13.1.10's `FieldCartesianOrbit.shiftPV`,
//! `KeplerianMotionCartesianUtility`, and `FieldKeplerianAnomalyUtility`.
//! Copyright CS GROUP and Orekit contributors. Licensed under Apache-2.0.

use crate::astro::math::ad::{FieldVec3, Grad, Vec3};
use crate::astro::math::fast_math;

const TWO_PI: f64 = 2.0 * fast_math::PI;

/// Compute the shifted inertial Cartesian position of a `FieldCartesianOrbit`
/// at time offset `time`, in 8-variable `Gradient` arithmetic
/// (`[x, y, z, vx, vy, vz, mass, time]`).
pub(super) fn shift_pv_position(
    position: [f64; 3],
    velocity: [f64; 3],
    acceleration: [f64; 3],
    mu_f64: f64,
    time: Grad<8>,
) -> Option<FieldVec3<8>> {
    let p = FieldVec3::new(
        Grad::variable(0, position[0]),
        Grad::variable(1, position[1]),
        Grad::variable(2, position[2]),
    );
    let v = FieldVec3::new(
        Grad::variable(3, velocity[0]),
        Grad::variable(4, velocity[1]),
        Grad::variable(5, velocity[2]),
    );
    if time.is_zero() {
        return Some(p);
    }
    let mu = Grad::<8>::constant(mu_f64);
    let shifted_p = predict_position(time, p, v, mu)?;
    if has_non_keplerian_acceleration(position, acceleration, mu_f64) {
        let a_in =
            FieldVec3::constant(Vec3::new(acceleration[0], acceleration[1], acceleration[2]));
        let r2 = p.norm_sq();
        let r = r2.sqrt();
        let non_keplerian = FieldVec3::lincomb2(Grad::ONE, a_in, r.mul(r2).reciprocal().mul(mu), p);
        Some(FieldVec3::lincomb2(
            Grad::ONE,
            shifted_p,
            time.square().mul_f64(0.5),
            non_keplerian,
        ))
    } else {
        Some(shifted_p)
    }
}

fn has_non_keplerian_acceleration(position: [f64; 3], acceleration: [f64; 3], mu: f64) -> bool {
    let p = Vec3::new(position[0], position[1], position[2]);
    let a = Vec3::new(acceleration[0], acceleration[1], acceleration[2]);
    let tolerance = mu * 1.0e-9;
    let a_times_r2 = a.scalar_mul(p.norm_sq());
    if a_times_r2.norm() < tolerance {
        return false;
    }
    let Some(unit_p) = p.normalize() else {
        return false;
    };
    a_times_r2.add(unit_p.scalar_mul(mu)).norm() > tolerance
}

fn predict_position(
    dt: Grad<8>,
    position: FieldVec3<8>,
    velocity: FieldVec3<8>,
    mu: Grad<8>,
) -> Option<FieldVec3<8>> {
    let r = position.norm();
    let a = r.div(r.mul(velocity.norm_sq()).div(mu).negate().add_f64(2.0));
    if a.value >= 0.0 {
        predict_position_elliptic(dt, position, velocity, mu, a, r)
    } else {
        predict_position_hyperbolic(dt, position, velocity, mu, a, r)
    }
}

fn predict_position_elliptic(
    dt: Grad<8>,
    position: FieldVec3<8>,
    velocity: FieldVec3<8>,
    mu: Grad<8>,
    a: Grad<8>,
    r: Grad<8>,
) -> Option<FieldVec3<8>> {
    let pv_m = position.cross(velocity);
    let mu_a = mu.mul(a);
    let e_se = position.dot(velocity).div(mu_a.sqrt());
    let e_ce = r.div(a).negate().add_f64(1.0);
    let e = e_ce.square().add(e_se.square()).sqrt();
    if e.value < 1.0e-8 {
        let mean_motion = mu.div(a.square().mul(a)).sqrt();
        let delta_m = mean_motion.mul(dt);
        let sqrt_a = a.sqrt();
        let sigma = e_se.mul(sqrt_a);
        let (sin_dm, cos_dm) = delta_m.sin_cos();
        let delta_e = delta_m
            .add(r.div(a).negate().add_f64(1.0).mul(sin_dm))
            .add(sigma.div(sqrt_a).mul(cos_dm.sub_f64(1.0)));
        let (sin_de, cos_de) = delta_e.sin_cos();
        let sqrt_mu = mu.sqrt();
        let f = a.div(r).mul(cos_de.sub_f64(1.0)).add_f64(1.0);
        let g = a
            .mul(sigma)
            .div(sqrt_mu)
            .mul(cos_de.negate().add_f64(1.0))
            .add(r.mul(sqrt_a.div(sqrt_mu)).mul(sin_de));
        return Some(FieldVec3::lincomb2(f, position, g, velocity));
    }

    let e0 = e_se.atan2(e_ce);
    let m0 = e0.sub(e_se);
    let e_plus_one = e.add_f64(1.0);
    let one_minus_e = e.negate().add_f64(1.0);
    let sqrt = e_plus_one.div(one_minus_e).sqrt();

    let v0 = sqrt.mul(e0.div_f64(2.0).tan()).atan().mul_f64(2.0);
    let p = rotate_frame_transform(pv_m, v0, position)?.normalize()?;
    let q = pv_m.cross(p).normalize()?;

    let sqrt_ratio = a.reciprocal().mul(mu).sqrt();
    let mean_motion = sqrt_ratio.div(a);
    let m1 = m0.add(mean_motion.mul(dt));
    let e1 = elliptic_mean_to_eccentric(e, m1);

    let (s_e, c_e) = e1.sin_cos();
    let s_e2m1 = one_minus_e.mul(e_plus_one).sqrt();
    let x = a.mul(c_e.sub(e));
    let y = a.mul(s_e2m1).mul(s_e);
    Some(FieldVec3::lincomb2(x, p, y, q))
}

fn predict_position_hyperbolic(
    dt: Grad<8>,
    position: FieldVec3<8>,
    velocity: FieldVec3<8>,
    mu: Grad<8>,
    a: Grad<8>,
    r: Grad<8>,
) -> Option<FieldVec3<8>> {
    let pv_m = position.cross(velocity);
    let mu_a = a.mul(mu);
    let e = Grad::ONE.sub(pv_m.norm_sq().div(mu_a)).sqrt();
    let e_plus_one = e.add_f64(1.0);
    let e_minus_one = e.sub_f64(1.0);
    let sqrt = e_plus_one.div(e_minus_one).sqrt();

    let e_sh = position.dot(velocity).div(mu_a.negate().sqrt());
    let e_ch = r.div(a).negate().add_f64(1.0);
    let h0 = e_ch.add(e_sh).div(e_ch.sub(e_sh)).log().div_f64(2.0);
    let m0 = e.mul(h0.sinh()).sub(h0);

    let v0 = sqrt.mul(h0.div_f64(2.0).tanh()).atan().mul_f64(2.0);
    let p = rotate_frame_transform(pv_m, v0, position)?.normalize()?;
    let q = pv_m.cross(p).normalize()?;

    let sqrt_ratio = a.reciprocal().negate().mul(mu).sqrt();
    let mean_motion = sqrt_ratio.div(a).negate();
    let m1 = m0.add(mean_motion.mul(dt));
    let h1 = hyperbolic_mean_to_eccentric(e, m1);

    let c_h = h1.cosh();
    let s_h = h1.sinh();
    let s_e2m1 = e_minus_one.mul(e_plus_one).sqrt();
    let x = a.mul(c_h.sub(e));
    let y = a.negate().mul(s_e2m1).mul(s_h);
    Some(FieldVec3::lincomb2(x, p, y, q))
}

/// `new FieldRotation<>(axis, angle, RotationConvention.FRAME_TRANSFORM).applyTo(u)`.
fn rotate_frame_transform(
    axis: FieldVec3<8>,
    angle: Grad<8>,
    u: FieldVec3<8>,
) -> Option<FieldVec3<8>> {
    let norm = axis.norm();
    if norm.value == 0.0 {
        return None;
    }
    let half_angle = angle.mul_f64(0.5);
    let (sin_ha, cos_ha) = half_angle.sin_cos();
    let coeff = sin_ha.div(norm);
    let q0 = cos_ha;
    let q1 = coeff.mul(axis.x);
    let q2 = coeff.mul(axis.y);
    let q3 = coeff.mul(axis.z);

    let x = u.x;
    let y = u.y;
    let z = u.z;
    let s = q1.mul(x).add(q2.mul(y)).add(q3.mul(z));
    Some(FieldVec3::new(
        q0.mul(x.mul(q0).sub(q2.mul(z).sub(q3.mul(y))))
            .add(s.mul(q1))
            .mul_f64(2.0)
            .sub(x),
        q0.mul(y.mul(q0).sub(q3.mul(x).sub(q1.mul(z))))
            .add(s.mul(q2))
            .mul_f64(2.0)
            .sub(y),
        q0.mul(z.mul(q0).sub(q1.mul(y).sub(q2.mul(x))))
            .add(s.mul(q3))
            .mul_f64(2.0)
            .sub(z),
    ))
}

fn elliptic_mean_to_eccentric(e: Grad<8>, m: Grad<8>) -> Grad<8> {
    let k1 = 3.0 * fast_math::PI + 2.0;
    let k2 = fast_math::PI - 1.0;
    let k3 = 6.0 * fast_math::PI - 1.0;
    let a = 3.0 * k2 * k2 / k1;
    let b = k3 * k3 / (6.0 * k1);

    let reduced_m = m.sub(
        m.add_f64(fast_math::PI)
            .sub(Grad::ZERO)
            .div_f64(TWO_PI)
            .floor()
            .mul_f64(TWO_PI),
    );

    let mut ecc = if reduced_m.abs().value < 1.0 / 6.0 {
        if fast_math::abs(reduced_m.value) < fast_math::SAFE_MIN {
            reduced_m
        } else {
            reduced_m.add(e.mul(reduced_m.mul_f64(6.0).cbrt().sub(reduced_m)))
        }
    } else {
        let pi = Grad::PI;
        if reduced_m.value < 0.0 {
            let w = reduced_m.add(pi);
            reduced_m.add(
                e.mul(
                    w.mul_f64(a)
                        .div(w.negate().add_f64(b))
                        .sub(pi)
                        .sub(reduced_m),
                ),
            )
        } else {
            let w = reduced_m.negate().add(pi);
            reduced_m.add(
                e.mul(
                    w.mul_f64(a)
                        .div(w.negate().add_f64(b))
                        .negate()
                        .sub(reduced_m)
                        .add(pi),
                ),
            )
        }
    };

    let e1 = e.negate().add_f64(1.0);
    let no_cancellation_risk = (e1.value + ecc.value * ecc.value / 6.0) >= 0.1;

    for _ in 0..2 {
        let (s_e, c_e) = ecc.sin_cos();
        let fdd = e.mul(s_e);
        let fddd = e.mul(c_e);
        let (f, mut fd) = if no_cancellation_risk {
            (ecc.sub(fdd).sub(reduced_m), fddd.negate().add_f64(1.0))
        } else {
            let s = ecc.mul_f64(0.5).sin();
            (
                e_me_sin_e(e, ecc).sub(reduced_m),
                e1.add(e.mul(s.square()).mul_f64(2.0)),
            )
        };
        let dee = f.mul(fd).div(f.mul(fdd).mul_f64(0.5).sub(fd.square()));
        let w = fd.add(dee.mul(fdd.add(dee.mul(fddd.div_f64(3.0)))).mul_f64(0.5));
        fd = fd.add(dee.mul(fdd.add(dee.mul(fddd).mul_f64(0.5))));
        ecc = ecc.sub(f.sub(dee.mul(fd.sub(w))).div(fd));
    }

    ecc.add(m).sub(reduced_m)
}

fn e_me_sin_e(e: Grad<8>, ecc: Grad<8>) -> Grad<8> {
    let mut x = e.negate().add_f64(1.0).mul(ecc.sin());
    let m_e2 = ecc.square().negate();
    let mut term = ecc;
    let mut d = 0.0;
    let mut x0 = f64::NAN;
    while x.value.to_bits() != x0.to_bits() && !(x.value.is_nan() && x0.is_nan()) {
        d += 2.0;
        term = term.mul(m_e2.div_f64(d * (d + 1.0)));
        x0 = x.value;
        x = x.sub(term);
    }
    x
}

fn hyperbolic_mean_to_eccentric(e: Grad<8>, m: Grad<8>) -> Grad<8> {
    let g1 = e.reciprocal();
    let l = m.div(e);
    let mut s = if l.value == 0.0 {
        Grad::ZERO
    } else {
        let sign = if l.value < 0.0 { -1.0 } else { 1.0 };
        let abs_l = l.abs();
        let initial = (abs_l.mul_f64(2.0).div(e).add_f64(1.8)).log();
        initial.mul_f64(sign).sinh()
    };
    for _ in 0..8 {
        let s2 = s.square().add_f64(1.0).sqrt();
        let f = s.sub(g1.mul(s.asinh())).sub(l);
        let fd = Grad::ONE.sub(g1.div(s2));
        let fdd = g1.mul(s).div(s2.mul(s.square().add_f64(1.0)));
        let ds = f.mul(fd).div(f.mul(fdd).mul_f64(0.5).sub(fd.square()));
        let next = s.add(ds);
        if s.value == next.value {
            break;
        }
        s = next;
    }
    s.asinh()
}
