//! The supported input range of [`iod`](super::iod) and [`lambert`](super::lambert).
//!
//! The limits are the doubles nearest to the stated numbers and belong to the
//! range. Each length is rounded once to the nearest double before it is compared
//! with them, and ratios are compared without rounding.

use std::cmp::Ordering;

use crate::astro::math::exact::{nearest, Dd, Formula, Real, Undecided};

/// Shortest nonzero length in km.
const MIN_LENGTH_KM: f64 = 1.0e-9;

/// Longest length in km.
const MAX_LENGTH_KM: f64 = 1.0e15;

/// Largest ratio of two nonzero lengths in one call.
const MAX_LENGTH_RATIO: f64 = 1.0e9;

/// Lowest speed in km/s that defines the plane of a transfer.
const MIN_SPEED_KM_S: f64 = 1.0e-9;

/// Highest speed in km/s that defines the plane of a transfer.
const MAX_SPEED_KM_S: f64 = 1.0e9;

/// Shortest time or time difference in s.
const MIN_TIME_S: f64 = 1.0e-9;

/// Longest time or time difference in s.
const MAX_TIME_S: f64 = 1.0e15;

/// Largest ratio of two time differences in one call.
const MAX_TIME_RATIO: f64 = 1.0e9;

/// Largest magnitude of an angle in rad.
const MAX_ANGLE_RAD: f64 = 1.0e9;

/// How an input is outside of the range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RangeViolation {
    NonFinite,
    ZeroOrTooSmallLength,
    LengthOrRatioOutOfRange,
    TimeNonPositive,
    TimeOutOfRange,
    AngleOutOfRange,
}

pub(super) fn all_finite3(v: &[f64; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// Checks that every argument is finite, and then:
///
/// - `radii`: lengths from [`MIN_LENGTH_KM`] to [`MAX_LENGTH_KM`] with a ratio of
///   at most [`MAX_LENGTH_RATIO`]. With `allow_zero_radius`, `[0, 0, 0]` is
///   accepted and has no part in the ratio.
/// - `times_s`: magnitudes from [`MIN_TIME_S`] to [`MAX_TIME_S`] with a ratio of at
///   most [`MAX_TIME_RATIO`], and positive with `require_positive_time`.
/// - `angles_rad`: magnitudes of at most [`MAX_ANGLE_RAD`].
pub(super) fn check_input_range(
    radii: &[[f64; 3]],
    allow_zero_radius: bool,
    times_s: &[f64],
    require_positive_time: bool,
    angles_rad: &[f64],
) -> Result<(), RangeViolation> {
    let is_finite =
        radii.iter().all(all_finite3) && times_s.iter().chain(angles_rad).all(|x| x.is_finite());
    if !is_finite {
        return Err(RangeViolation::NonFinite);
    }
    check_lengths(radii, allow_zero_radius)?;
    check_times(times_s, require_positive_time)?;
    if angles_rad.iter().any(|angle| angle.abs() > MAX_ANGLE_RAD) {
        return Err(RangeViolation::AngleOutOfRange);
    }
    Ok(())
}

/// Whether the length of `v` is a speed that may define the plane of a transfer.
pub(super) fn is_speed_in_range(v: [f64; 3]) -> bool {
    rounded_length(v, MAX_SPEED_KM_S).is_some_and(|speed| speed >= MIN_SPEED_KM_S)
}

fn check_lengths(radii: &[[f64; 3]], allow_zero: bool) -> Result<(), RangeViolation> {
    // Away from the limits, lengths with an error of a few roundings decide.
    let (mut least, mut most) = (f64::INFINITY, 0.0_f64);
    for v in radii {
        if allow_zero && *v == [0.0; 3] {
            continue;
        }
        let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        least = least.min(length);
        most = most.max(length);
    }
    if least > 1.001 * MIN_LENGTH_KM
        && most < 0.999 * MAX_LENGTH_KM
        && most < 0.999 * MAX_LENGTH_RATIO * least
    {
        return Ok(());
    }
    check_rounded_lengths(radii, allow_zero)
}

/// [`check_lengths`] with every length rounded once.
#[cold]
fn check_rounded_lengths(radii: &[[f64; 3]], allow_zero: bool) -> Result<(), RangeViolation> {
    let (mut least, mut most) = (f64::INFINITY, 0.0_f64);
    for v in radii {
        if allow_zero && *v == [0.0; 3] {
            continue;
        }
        let length =
            rounded_length(*v, MAX_LENGTH_KM).ok_or(RangeViolation::LengthOrRatioOutOfRange)?;
        if length < MIN_LENGTH_KM {
            return Err(RangeViolation::ZeroOrTooSmallLength);
        }
        least = least.min(length);
        most = most.max(length);
    }
    if is_ratio_above(most, least, MAX_LENGTH_RATIO) {
        return Err(RangeViolation::LengthOrRatioOutOfRange);
    }
    Ok(())
}

fn check_times(times_s: &[f64], require_positive: bool) -> Result<(), RangeViolation> {
    let (mut least, mut most) = (f64::INFINITY, 0.0_f64);
    for &time in times_s {
        if time == 0.0 || (require_positive && time < 0.0) {
            return Err(RangeViolation::TimeNonPositive);
        }
        let size = time.abs();
        if !(MIN_TIME_S..=MAX_TIME_S).contains(&size) {
            return Err(RangeViolation::TimeOutOfRange);
        }
        least = least.min(size);
        most = most.max(size);
    }
    if is_ratio_above(most, least, MAX_TIME_RATIO) {
        return Err(RangeViolation::TimeOutOfRange);
    }
    Ok(())
}

/// `most / least > limit` for values in range, without rounding. Without any
/// values, `most` is zero.
fn is_ratio_above(most: f64, least: f64, limit: f64) -> bool {
    most > 0.0 && Dd::product(least, limit).compare(Dd::from(most)) == Some(Ordering::Less)
}

/// The length of a vector.
struct Length([f64; 3]);

impl Formula<1> for Length {
    fn evaluate<T: Real>(&self) -> [T; 1] {
        let [x, y, z] = self.0.map(T::from);
        [(x * x + y * y + z * z).sqrt()]
    }
}

/// The length rounded once, or nothing if it is above `most`.
fn rounded_length(v: [f64; 3], most: f64) -> Option<f64> {
    // A length is not below its components. The others have no overflow.
    if v.iter().any(|component| component.abs() > most) {
        return None;
    }
    let [length] = nearest(&Length(v)).or_else(Undecided::assume).ok()?;
    (length <= most).then_some(length)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::BigRational;

    fn exact(x: f64) -> BigRational {
        BigRational::from_float(x).expect("finite")
    }

    /// `|v|^2` against the square of the midpoint of two neighboring doubles.
    fn against_midpoint(v: [f64; 3], a: f64, b: f64) -> Ordering {
        let square = v.iter().map(|&x| exact(x) * exact(x)).sum::<BigRational>();
        let middle = (exact(a) + exact(b)) / exact(2.0);
        square.cmp(&(&middle * &middle))
    }

    /// Vectors whose length is within a few steps of `limit`, as `x` along one
    /// axis and what is left of the length along the two others.
    fn vectors_near(limit: f64) -> Vec<[f64; 3]> {
        let mut vectors = Vec::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut uniform = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / 9_007_199_254_740_992.0
        };
        for _ in 0..4_000 {
            let (height, azimuth) = (2.0 * uniform() - 1.0, 6.3 * uniform());
            let flat = (1.0 - height * height).sqrt();
            let mut v = [
                limit * flat * libm::cos(azimuth),
                limit * flat * libm::sin(azimuth),
                limit * height,
            ];
            let axis = (3.0 * uniform()) as usize;
            for _ in 0..(3.0 * uniform()) as usize {
                v[axis] = v[axis].next_up();
            }
            vectors.push(v);
        }
        vectors
    }

    /// Both ends of the lengths, decided on `|v|^2` in rational numbers. A sum of
    /// doubles is wrong for some of these vectors.
    #[test]
    fn ends_of_the_lengths_are_decided_on_the_length_rounded_once() {
        let (mut accepted, mut refused, mut different) = (0, 0, 0);
        let mut count = |v: [f64; 3], expected: bool, rounded_often: bool| {
            let [x, y, z] = v;
            for v in [v, [y, z, x], [-z, x, -y]] {
                assert_eq!(
                    check_input_range(&[v], false, &[], false, &[]).is_ok(),
                    expected,
                    "{v:?}"
                );
            }
            *if expected {
                &mut accepted
            } else {
                &mut refused
            } += 1;
            different += usize::from(rounded_often != expected);
        };
        let length = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        for v in vectors_near(MAX_LENGTH_KM) {
            let end = against_midpoint(v, MAX_LENGTH_KM, MAX_LENGTH_KM.next_up());
            // The significand of the limit is even, so a tie goes to the limit.
            count(v, end.is_le(), length(v) <= MAX_LENGTH_KM);
        }
        for v in vectors_near(MIN_LENGTH_KM) {
            let end = against_midpoint(v, MIN_LENGTH_KM.next_down(), MIN_LENGTH_KM);
            assert_ne!(end, Ordering::Equal);
            count(v, end.is_gt(), length(v) >= MIN_LENGTH_KM);
        }
        assert!(accepted > 1_000 && refused > 1_000 && different > 100);
    }

    /// The largest ratio is compared without rounding the product.
    #[test]
    fn ends_of_the_ratios_are_decided_without_rounding() {
        let mut short = 1.0_f64;
        for _ in 0..200 {
            short = (short * 1.37).next_up();
            let long = short * MAX_LENGTH_RATIO;
            for most in [long.next_down(), long, long.next_up()] {
                let is_above = exact(most) > exact(short) * exact(MAX_LENGTH_RATIO);
                for (radii, times) in [
                    (vec![[0.0, short, 0.0], [0.0, 0.0, most]], vec![]),
                    (vec![], vec![most, -short]),
                ] {
                    if most > MAX_LENGTH_KM {
                        continue;
                    }
                    let is_refused = check_input_range(&radii, false, &times, false, &[]).is_err();
                    assert_eq!(is_refused, is_above, "{short:e} {most:e}");
                }
            }
        }
    }

    #[test]
    fn zeros_count_only_where_they_are_allowed() {
        let radii = [[0.0; 3], [7_000.0, 0.0, 0.0], [-0.0; 3]];
        let check = |allow| check_input_range(&radii, allow, &[], false, &[]);
        assert_eq!(check(true), Ok(()));
        assert_eq!(check(false), Err(RangeViolation::ZeroOrTooSmallLength));
        assert_eq!(
            check_input_range(&[[0.0; 3]; 3], true, &[], false, &[]),
            Ok(())
        );
        let least = f64::from_bits(1);
        assert_eq!(
            check_input_range(&[[least, 0.0, 0.0]], true, &[], false, &[]),
            Err(RangeViolation::ZeroOrTooSmallLength)
        );
    }
}
