//! Carrier scaling of a single-frequency ionospheric group delay.
//!
//! The broadcast Klobuchar model and the IONEX slant delay give the group
//! delay on GPS L1. RTKLIB `rescode` (pntpos.c) carries it to the signal's
//! carrier with `dion*=SQR(FREQL1/freq)`: a quotient, its square and a
//! product, each rounded to binary64.

use crate::constants::F_L1_HZ;

/// The L1 group delay `delay_l1_m` carried to the carrier `frequency_hz`, a
/// positive finite frequency, as RTKLIB `rescode` carries it:
/// `dion*=SQR(FREQL1/freq)`.
///
/// Wherever RTKLIB's quotient, square and product are finite, this is
/// RTKLIB's result, underflow to a subnormal or zero included. Below about
/// 1.2e-145 Hz the square leaves the binary64 range, and below about
/// 8.8e-300 Hz the quotient does. RTKLIB's delay is then infinite, or NaN for
/// a zero L1 delay such as `ionmodel` gives at the horizon, even where the
/// delay on the carrier is finite. There:
///
/// - a zero L1 delay is zero on every carrier, with its sign;
/// - any other L1 delay is carried by the same three operations on the
///   significands of their operands, with the binary exponents added
///   separately, and the result is restored from its significand and
///   exponent. Each operation rounds as RTKLIB's would with an unbounded
///   exponent range. The restored delay is at least `2^-50` m in magnitude,
///   so it is normal, or infinite where that rounded delay is outside the
///   binary64 range.
///
/// A product that leaves the range with finite operands is infinite either
/// way. A non-finite `delay_l1_m` is scaled as RTKLIB scales it.
pub(crate) fn carrier_delay_m(delay_l1_m: f64, frequency_hz: f64) -> f64 {
    let ratio = F_L1_HZ / frequency_hz;
    let delay_m = delay_l1_m * (ratio * ratio);
    if delay_m.is_finite() || !delay_l1_m.is_finite() {
        delay_m
    } else if delay_l1_m == 0.0 {
        delay_l1_m
    } else {
        carrier_delay_by_exponents_m(delay_l1_m, frequency_hz)
    }
}

/// `delay_l1_m * SQR(FREQL1/frequency_hz)` with RTKLIB's three roundings and
/// an unbounded exponent range, restored to binary64.
///
/// With `frequency_hz = f 2^e` and `f` in `[0.5, 1)`, the quotient
/// `FREQL1 / f` lies in `(FREQL1, 2 FREQL1]`, so it is normal and rounds as
/// `FREQL1 / frequency_hz` rounds with an unbounded exponent range, scaled by
/// `2^-e`. The square and the product of significands in `[0.5, 1)` lie in
/// `[0.125, 1)` and are normal too. Only the restoring `ldexp` meets the
/// binary64 range, and it is exact wherever its result is normal.
#[cold]
fn carrier_delay_by_exponents_m(delay_l1_m: f64, frequency_hz: f64) -> f64 {
    let (frequency_significand, frequency_exponent) = libm::frexp(frequency_hz);
    let (ratio, ratio_exponent) = libm::frexp(F_L1_HZ / frequency_significand);
    let ratio_exponent = ratio_exponent - frequency_exponent;
    let (square, square_exponent) = libm::frexp(ratio * ratio);
    let square_exponent = square_exponent + 2 * ratio_exponent;
    let (l1, l1_exponent) = libm::frexp(delay_l1_m);
    let (delay, delay_exponent) = libm::frexp(square * l1);
    libm::ldexp(delay, delay_exponent + square_exponent + l1_exponent)
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::carrier_delay_m;
    use crate::constants::{F_E5A_HZ, F_L1_HZ, F_L2_HZ};

    /// RTKLIB's `dion*=SQR(FREQL1/freq)` in binary64.
    fn rtklib(delay_l1_m: f64, frequency_hz: f64) -> f64 {
        let ratio = F_L1_HZ / frequency_hz;
        delay_l1_m * (ratio * ratio)
    }

    #[test]
    fn carrier_delay_keeps_every_finite_rtklib_scaling() {
        // Ordinary carriers, a delay that underflows to a subnormal and to
        // zero, a square that underflows, and the last frequencies at which
        // RTKLIB's square and product are finite.
        let cases = [
            (2.5, F_L1_HZ),
            (2.5, F_L2_HZ),
            (-2.5, F_E5A_HZ),
            (-0.0, F_L2_HZ),
            (1.0e-300, 1.0e18),
            (1.0e-300, 1.0e30),
            (1.0, 1.0e160),
            (1.0, f64::MAX),
            (0.5, 1.2e-145),
            (f64::MAX, F_L1_HZ),
        ];
        for (delay_l1_m, frequency_hz) in cases {
            let want = rtklib(delay_l1_m, frequency_hz);
            assert!(want.is_finite(), "{delay_l1_m:e} at {frequency_hz:e} Hz");
            assert_eq!(
                carrier_delay_m(delay_l1_m, frequency_hz).to_bits(),
                want.to_bits(),
                "{delay_l1_m:e} at {frequency_hz:e} Hz"
            );
        }
        assert_eq!(rtklib(1.0e-300, 1.0e30), 0.0);
        assert!(rtklib(1.0e-300, 1.0e18).is_subnormal());
    }

    #[test]
    fn carrier_delay_keeps_the_sign_of_a_zero_where_rtklib_gives_nan() {
        for frequency_hz in [1.0e-145, 1.0e-300, f64::from_bits(1)] {
            for zero in [0.0_f64, -0.0] {
                assert!(rtklib(zero, frequency_hz).is_nan());
                assert_eq!(
                    carrier_delay_m(zero, frequency_hz).to_bits(),
                    zero.to_bits(),
                    "{zero:e} at {frequency_hz:e} Hz"
                );
            }
        }
    }

    #[test]
    fn carrier_delay_passes_a_non_finite_l1_delay_through() {
        assert!(carrier_delay_m(f64::NAN, F_L2_HZ).is_nan());
        assert_eq!(carrier_delay_m(f64::INFINITY, F_L2_HZ), f64::INFINITY);
        assert!(carrier_delay_m(f64::INFINITY, f64::MAX).is_nan());
    }

    /// Where RTKLIB's quotient or square leaves the binary64 range, the delay
    /// is checked against the exact `delay * (F_L1 / f)^2` on the binary
    /// operands, from mpmath at 60 digits.
    ///
    /// Bound: the quotient, the square and the product are each rounded once
    /// with an unbounded exponent range and the restoring `ldexp` is exact, so
    /// the delay is the exact value times `(1 + d1)^2 (1 + d2) (1 + d3)` with
    /// each `|d| <= 2^-53`, within `(1 + 2^-53)^4 - 1 < 4.0000001 * 2^-53`
    /// relative. The reference parsed to binary64 is within `2^-53` of the
    /// mpmath value, so the two agree within `5.0000001 * 2^-53`, under
    /// `2^-50`, relative.
    #[test]
    fn carrier_delay_recovers_overflowing_scaling_within_its_rounding_bound() {
        let cases: [(f64, f64, &str); 4] = [
            // One TECU of zenith delay on L1, `40.30E16/FREQL1/FREQL1`, and
            // its negation: the square overflows.
            (
                f64::from_bits(0x3fc4_c89e_cfea_f177),
                1.0e-145,
                "4.0300000000000009956749171704163050296073810973e307",
            ),
            (
                -f64::from_bits(0x3fc4_c89e_cfea_f177),
                1.0e-145,
                "-4.0300000000000009956749171704163050296073810973e307",
            ),
            // The quotient overflows too, and the L1 delay is the smallest
            // subnormal.
            (
                f64::from_bits(1),
                1.0e-300,
                "1.2262453287175700427646483454097484524350022280943e295",
            ),
            (
                1.0e-20,
                1.0e-154,
                "2.4819481763999999983516757077565805519661926343879e306",
            ),
        ];
        for (delay_l1_m, frequency_hz, reference) in cases {
            let at = format!("{delay_l1_m:e} m at {frequency_hz:e} Hz");
            assert!(!rtklib(delay_l1_m, frequency_hz).is_finite(), "{at}");
            let delay = carrier_delay_m(delay_l1_m, frequency_hz);
            let reference: f64 = reference.parse().expect("reference");
            #[allow(clippy::disallowed_methods)] // literal exponent
            let tol = reference.abs() * 2.0_f64.powi(-50);
            assert!(
                (delay - reference).abs() <= tol,
                "{at}: {delay:e} against {reference:e}"
            );
        }
        // Regression lock of the one-TECU delay's bits.
        let one_tecu = carrier_delay_m(f64::from_bits(0x3fc4_c89e_cfea_f177), 1.0e-145);
        assert_eq!(
            one_tecu.to_bits(),
            0x7fcc_b1ce_30f7_fcc2,
            "{:#018x}",
            one_tecu.to_bits()
        );
    }

    #[test]
    fn carrier_delay_outside_the_binary64_range_is_infinite() {
        // About 140 times the largest finite delay, and a product that leaves
        // the range with finite operands.
        assert_eq!(
            carrier_delay_m(1.0, 1.0e-146).to_bits(),
            f64::INFINITY.to_bits()
        );
        assert_eq!(
            carrier_delay_m(-1.0, 1.0e-146).to_bits(),
            f64::NEG_INFINITY.to_bits()
        );
        assert_eq!(carrier_delay_m(1.0e300, 1.0e5), f64::INFINITY);
    }
}
