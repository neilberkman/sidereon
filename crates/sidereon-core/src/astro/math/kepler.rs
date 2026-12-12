//! Orekit's elliptic Kepler equation with univariate derivatives.

use super::{dual::Dual, fast_math};
use core::f64::consts::{PI, TAU};

const K1: f64 = 3.0 * PI + 2.0;
const K2: f64 = PI - 1.0;
const K3: f64 = 6.0 * PI - 1.0;
pub(crate) const GOODING_A: f64 = 3.0 * K2 * K2 / K1;
pub(crate) const GOODING_B: f64 = K3 * K3 / (6.0 * K1);

/// Odell and Gooding's S12 starter and two Halley/Newton iterations.
pub(crate) fn elliptic_mean_to_eccentric(e: f64, mean: Dual) -> Dual {
    let reduced = mean.offset(-((mean.v + PI) * (1.0 / TAU)).floor() * TAU);
    let e = Dual::constant(e);
    let mut eccentric = if reduced.v.abs() < 1.0 / 6.0 {
        if reduced.v.abs() < fast_math::SAFE_MIN {
            reduced
        } else {
            reduced + e * ((reduced * 6.0).cbrt() - reduced)
        }
    } else if reduced.v < 0.0 {
        let w = reduced.offset(PI);
        reduced + e * ((w * GOODING_A / (-w).offset(GOODING_B)).offset(-PI) - reduced)
    } else {
        let w = (-reduced).offset(PI);
        reduced + e * (-(w * GOODING_A / (-w).offset(GOODING_B)) - reduced).offset(PI)
    };

    let e1 = (-e).offset(1.0);
    let no_cancellation = (e1.v + eccentric.v * eccentric.v / 6.0) >= 0.1;
    for _ in 0..2 {
        let (sin, cos) = eccentric.sin_cos();
        let fdd = e * sin;
        let fddd = e * cos;
        let (f, mut fd) = if no_cancellation {
            ((eccentric - fdd) - reduced, (-fddd).offset(1.0))
        } else {
            let s = (eccentric * 0.5).sin();
            (
                eccentric_minus_e_sin_e(e1, eccentric) - reduced,
                e1 + e * s.square() * 2.0,
            )
        };
        let dee = f * fd / ((f * fdd) * 0.5 - fd.square());
        let w = fd + dee * (fdd + dee * (fddd * (1.0 / 3.0))) * 0.5;
        fd = fd + dee * (fdd + (dee * fddd) * 0.5);
        eccentric = eccentric - (f - dee * (fd - w)) / fd;
    }
    (eccentric + mean) - reduced
}

fn eccentric_minus_e_sin_e(e1: Dual, eccentric: Dual) -> Dual {
    let mut value = e1 * eccentric.sin();
    let negative_square = -eccentric.square();
    let mut term = eccentric;
    let mut d = 0.0;
    loop {
        d += 2.0;
        term = term * (negative_square * (1.0 / (d * (d + 1.0))));
        let next = value - term;
        if next.v.to_bits() == value.v.to_bits() || next.v.is_nan() {
            return next;
        }
        value = next;
    }
}

pub(crate) fn elliptic_eccentric_to_true(e: f64, eccentric: Dual) -> Dual {
    let e = Dual::constant(e);
    let beta = e / (-e.square()).offset(1.0).sqrt().offset(1.0);
    let (sin, cos) = eccentric.sin_cos();
    eccentric + ((beta * sin) / -(beta * cos).offset(-1.0)).atan() * 2.0
}
